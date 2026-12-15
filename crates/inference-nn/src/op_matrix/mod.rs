//! The op matrix (`inference_tensor::op_matrix`) over the layers models build: each GGUF weight type the quantizer
//! writes, built as the GGUF loader builds it, at decode, verify and prompt row counts, against the dense product of
//! its dequantized weight.

use std::sync::Arc;

use inference_quant::requantize::{Quantizer, quantize_matrix, writable_types};
use inference_quant::{GgufType, QuantMethod, gguf_linear};
use inference_tensor::op_matrix::{Case, check_gaps, spread, sweep};
use inference_tensor::{Device, Result};

// output rows and columns: whole 256-value blocks, 11 of them so no thread stride divides the row evenly
const OUT: usize = 256;
const COLS: usize = 2816;
// decode, a verify step, the prompt kernels' threshold, a prompt chunk and past the int8 matrix-core threshold
const ROWS: [usize; 5] = [1, 3, 8, 70, 200];
// activations rounded to int8 blocks leave ~0.6% of the outputs' RMS a value, the worst of 51k outputs ~3%
const QUANTIZED_TOLERANCE: f32 = 5e-2;
const WEIGHT_SEED: u64 = 31;
const ACTIVATION_SEED: u64 = 32;
// the loader's default for decoders: tile the weights the multi-row matvec reads where the device takes them
const MULTI_ROW_DECODE: bool = true;

fn layer(ty: GgufType, bytes: &[u8], device: &Device) -> Result<Arc<dyn QuantMethod>> {
    gguf_linear(ty, &[OUT, COLS], bytes.to_vec(), device, MULTI_ROW_DECODE)
}

fn quantized_cases() -> Vec<Case> {
    let values = spread(OUT * COLS, WEIGHT_SEED);
    // a flat importance per column: the grid types refuse to quantize without one
    let imatrix = vec![1.0f32; COLS];
    let mut cases = Vec::new();
    for ty in writable_types() {
        let bytes =
            match quantize_matrix(ty, COLS, &values, Some(&imatrix), OUT, Quantizer::default()) {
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

fn gap_list(backend: &str) -> String {
    format!(
        "{}/src/op_matrix/{backend}.gaps",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[test]
fn cpu_quantized_op_matrix_matches_its_gap_list() {
    check_gaps(&sweep(&Device::Cpu, &quantized_cases()), &gap_list("cpu"));
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_quantized_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check_gaps(&sweep(&device, &quantized_cases()), &gap_list("cuda"));
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_quantized_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check_gaps(
        &sweep(&device, &quantized_cases()),
        &gap_list(&format!("vulkan-{vendor}")),
    );
}
