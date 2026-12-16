//! The op matrix (`inference_tensor::op_matrix`) over the layers models build: each GGUF weight type the quantizer
//! writes, built as the GGUF loader builds it, at decode, verify and prompt row counts, against the dense product of
//! its dequantized weight; and each type's gated expert stacks, read from a GGUF as a MoE layer reads them, and
//! unquantized ones from a checkpoint in the dtype under test, against the routed products of the dequantized stacks.

use std::io::Write;
use std::sync::Arc;

use inference_quant::requantize::{Quantizer, quantize_matrix, writable_types};
use inference_quant::{GgufType, QuantMethod, gguf_linear};
use inference_tensor::op_matrix::{Case, check_gaps, spread, sweep};
use inference_tensor::quantized::gguf_file;
use inference_tensor::{DType, Device, Result, Tensor};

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
const WEIGHT_SEED: u64 = 31;
const ACTIVATION_SEED: u64 = 32;
// the loader's default for decoders: tile the weights the multi-row matvec reads where the device takes them
const MULTI_ROW_DECODE: bool = true;
// the types the quantizer does not write, built from a byte pattern with each block's scale set to a moderate value
const PATTERN_TYPES: [GgufType; 2] = [GgufType::Mxfp4, GgufType::Nvfp4];
// MXFP4: an E8M0 exponent leads each 17-byte block; 2^-6 to 2^-3
const MXFP4_BLOCK_BYTES: usize = 17;
const MXFP4_EXPONENTS: std::ops::Range<u8> = 121..125;
// NVFP4: four UE4M3 scales lead each 36-byte block; 2^-4 to 2^-4 * 1.875, as MXFP4's weights
const NVFP4_BLOCK_BYTES: usize = 36;
const NVFP4_SCALES: usize = 4;
const NVFP4_SCALE_BYTES: std::ops::Range<u8> = 0x18..0x20;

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

// `values` (rows of `cols`, in stacks of `rows` with an importance each) in `ty`: quantized where the quantizer
// writes the type, else a byte pattern with moderate scales (the reference dequantizes the same bytes either way)
fn type_blocks(
    ty: GgufType,
    values: &[f32],
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<Vec<u8>> {
    if !PATTERN_TYPES.contains(&ty) {
        // a flat importance per column: the grid types refuse to quantize without one
        let imatrix = vec![1.0f32; cols * (values.len() / (rows * cols))];
        return quantize_matrix(ty, cols, values, Some(&imatrix), rows, Quantizer::default());
    }
    let Some(row_bytes) = ty.row_bytes(cols) else {
        inference_tensor::bail!("{ty:?} has no blocks for rows of {cols}");
    };
    let mut state = seed | 1;
    let mut bytes: Vec<u8> = (0..values.len() / cols * row_bytes)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect();
    let (block_bytes, scales, range) = match ty {
        GgufType::Mxfp4 => (MXFP4_BLOCK_BYTES, 1, MXFP4_EXPONENTS),
        _ => (NVFP4_BLOCK_BYTES, NVFP4_SCALES, NVFP4_SCALE_BYTES),
    };
    let span = range.end - range.start;
    for block in bytes.chunks_exact_mut(block_bytes) {
        for scale in &mut block[..scales] {
            *scale = range.start + *scale % span;
        }
    }
    Ok(bytes)
}

fn matrix_types() -> impl Iterator<Item = GgufType> {
    writable_types().chain(PATTERN_TYPES)
}

fn quantized_cases() -> Vec<Case> {
    let values = spread(OUT * COLS, WEIGHT_SEED);
    let mut cases = Vec::new();
    for ty in matrix_types() {
        let bytes = match type_blocks(ty, &values, OUT, COLS, WEIGHT_SEED) {
            Ok(bytes) => Arc::new(bytes),
            Err(e) => panic!("{ty:?} does not quantize: {e}"),
        };
        for rows in ROWS {
            let bytes = bytes.clone();
            cases.push(
                Case::new(format!("{ty:?}_{rows}_rows").to_lowercase(), move |i| {
                    let x = i.x(&[1, rows, COLS], ACTIVATION_SEED)?;
                    if i.is_reference() {
                        let dense = layer(ty, &bytes, &Device::Cpu)?.dequantize_w()?;
                        return x.broadcast_matmul(&dense.t()?);
                    }
                    layer(ty, &bytes, i.device())?.forward(&x)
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
        let bytes = type_blocks(ty, &values, rows, cols, seed)?;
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

// the routed SwiGLU over the dequantized stacks, in F32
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
    let mut rows = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let xt = x.narrow(0, t, 1)?;
        let mut sum = Tensor::zeros((1, HIDDEN), DType::F32, &Device::Cpu)?;
        for k in 0..TOP_K {
            let e = ids[t][k] as usize;
            let g = xt.matmul(&gate.get(e)?.t()?)?;
            let u = xt.matmul(&up.get(e)?.t()?)?;
            let h = (g.silu()? * u)?;
            sum = (sum + (h.matmul(&down.get(e)?.t()?)? * f64::from(weights[t][k]))?)?;
        }
        rows.push(sum);
    }
    Tensor::cat(&rows, 0)?.reshape((1, tokens, HIDDEN))
}

fn expert_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for ty in matrix_types() {
        let file = Arc::new(expert_file(ty).unwrap_or_else(|e| panic!("{ty:?} experts: {e}")));
        for tokens in TOKENS {
            let file = file.clone();
            cases.push(
                Case::new(
                    format!("experts_{ty:?}_{tokens}_tokens").to_lowercase(),
                    move |i| {
                        let x = i.x(&[1, tokens, HIDDEN], ACTIVATION_SEED)?;
                        let (ids, weights) = routes(tokens, i)?;
                        if i.is_reference() {
                            return routed_reference(&file.dense, &x, &ids, &weights);
                        }
                        experts(file.file.path(), &SHAPE, i.device(), i.dtype())?
                            .forward(&x, weights, &ids)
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
    TOKENS
        .into_iter()
        .map(|tokens| {
            Case::new(format!("experts_dense_{tokens}_tokens"), move |i| {
                let x = i.x(&[1, tokens, HIDDEN], ACTIVATION_SEED)?;
                let (ids, weights) = routes(tokens, i)?;
                if i.is_reference() {
                    return routed_reference(&dense_stacks(i)?, &x, &ids, &weights);
                }
                dense_experts(i)?.forward(&x, weights, &ids)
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

fn gap_list(backend: &str) -> String {
    format!(
        "{}/src/op_matrix/{backend}.gaps",
        env!("CARGO_MANIFEST_DIR")
    )
}

// the paged cache on its own list, where the build has a paged backend for the device (a GPU build has none on the
// CPU, and the loader turns paging off there)
fn check(device: &Device, backend: &str) {
    check_gaps(&sweep(device, &all()), &gap_list(backend));
    if crate::utils::paged_attn_supported_on(device) {
        check_gaps(
            &sweep(device, &paged::paged_cases()),
            &gap_list(&format!("{backend}-paged")),
        );
    }
    check_gaps(
        &sweep(device, &loaders::loader_cases()),
        &gap_list(&format!("{backend}-loaders")),
    );
}

#[test]
fn cpu_quantized_op_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_quantized_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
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
