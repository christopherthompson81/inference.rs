//! The op matrix (`inference_tensor::op_matrix`) over tiny 3D reconstruction / generation modules (TRELLIS.2
//! SparseConv, StructureDecoder, ShapeFlow DiT, ShapeDecoder, ShapeEncoder, LATO.2 full and shifted-window sparse
//! transformers, and Gaussian splatting SSIM) on CPU, CUDA, and Vulkan in F32, BF16, and F16.

use inference_recon::lato2::transformer::{AttnMode, Positions, Stack, StackSpec};
use inference_recon::splatting::ssim::{ssim, window};
use inference_recon::trellis2::decoder::{DecoderSpec, ShapeDecoder, Subdivision};
use inference_recon::trellis2::dit::DitSpec;
use inference_recon::trellis2::encoder::{EncoderSpec, Hierarchy, ShapeEncoder};
use inference_recon::trellis2::shape_flow::{ShapeFlow, ShapeFlowSpec};
use inference_recon::trellis2::sparse::{Neighbors, SparseConv};
use inference_recon::trellis2::structure::{StructureDecoder, StructureDecoderSpec, grid_cells};
use inference_recon::trellis2::voxelize::DualGrid;
use inference_tensor::nn::VarBuilder;
use inference_tensor::op_matrix::{Case, Entry, Inputs, check_gaps, sweep};
use inference_tensor::{DType, Device, Result, Tensor};

use super::{BASELINE_FACTOR, SeededWeights, gap_list, seeded_input, seeded_unit_input};

const MIN_F32_TOL: f32 = 2e-3;
const MIN_F16_TOL: f32 = 5e-3;
const MIN_BF16_TOL: f32 = 2e-2;

fn run_trellis2_sparse_conv(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let coords = grid_cells(4);
    let neighbors = Neighbors::new(&coords, &dev)?;
    let vb = VarBuilder::from_backend(Box::new(SeededWeights::default()), DType::F32, dev.clone());
    let conv = SparseConv::load_dense(16, 32, dtype, vb)?;
    let feats = seeded_input(&[coords.len(), 16], 0xE101, dtype, &dev)?;
    conv.forward(&feats, &neighbors)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)
}

fn run_trellis2_structure_dec(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let spec = StructureDecoderSpec {
        latent: 8,
        channels: [32, 16, 8],
        res_blocks: 1,
        middle_blocks: 1,
    };
    let vb = VarBuilder::from_backend(Box::new(SeededWeights::default()), DType::F32, dev.clone());
    let dec = StructureDecoder::load(spec, 2, dtype, vb)?;
    let latent = seeded_input(&[8, 8], 0xE102, DType::F32, &dev)?;
    let out = dec.forward(&latent)?.to_device(&Device::Cpu)?;
    let n = out.elem_count();
    out.reshape((1, n))
}

fn run_trellis2_shape_flow(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let channels = 48;
    let spec = ShapeFlowSpec {
        dit: DitSpec {
            channels,
            cond_channels: 32,
            blocks: 2,
            heads: 2,
            mlp: 96,
            share_mod: true,
            qk_norm: true,
            cross_qk_norm: true,
            rope_first: false,
        },
        in_channels: 8,
        out_channels: 8,
    };
    let unchecked =
        (0..spec.dit.blocks).map(|b| (format!("blocks.{b}.modulation"), vec![6 * channels]));
    let vb = VarBuilder::from_backend(
        Box::new(SeededWeights::with_unchecked(unchecked)),
        DType::F32,
        dev.clone(),
    );
    let flow = ShapeFlow::load(spec, dtype, vb)?;
    let coords: Vec<[usize; 3]> = (0..16).map(|k| [k / 4, (k / 2) % 2, k % 2]).collect();
    let rope = flow.rope(&coords)?;
    let cond = seeded_input(&[2, 6, 32], 0xE103, DType::F32, &dev)?;
    let kv = flow.condition(&cond)?;
    let x = seeded_input(&[2, 16, 8], 0xE104, DType::F32, &dev)?;
    flow.forward(&x, 500.0, &rope, &kv)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .reshape((32, 8))
}

fn run_trellis2_shape_dec(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let spec = DecoderSpec {
        channels: [64, 32, 16, 8, 8],
        blocks: [1, 1, 1, 1, 0],
        latent: 8,
        out_channels: 7,
    };
    let vb = VarBuilder::from_backend(Box::new(SeededWeights::default()), DType::F32, dev.clone());
    let dec = ShapeDecoder::load(spec, dtype, vb)?;
    let coords = vec![[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
    // Fixed deterministic guide subdivisions so every backend decodes the exact same sparse topology
    let mut guide: Vec<Subdivision> = Vec::with_capacity(4);
    let mut count = coords.len();
    for stage in 0..4 {
        let keep = [
            true,
            stage % 2 == 0,
            false,
            false,
            false,
            false,
            false,
            stage % 2 == 1,
        ];
        guide.push(vec![keep; count]);
        count *= 2;
    }
    let latents = seeded_input(&[coords.len(), 8], 0xE105, DType::F32, &dev)?;
    let (sparse, _) = dec.forward(&coords, &latents, Some(&guide), &mut |_, _| {})?;
    sparse.feats.to_dtype(DType::F32)?.to_device(&Device::Cpu)
}

fn run_trellis2_shape_enc(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let spec = EncoderSpec {
        channels: [8, 16, 32, 64, 64],
        blocks: [0, 1, 1, 1, 1],
        latent: 8,
    };
    let vb = VarBuilder::from_backend(Box::new(SeededWeights::default()), DType::F32, dev.clone());
    let enc = ShapeEncoder::load(spec, dtype, vb)?;
    let cells: Vec<[i32; 3]> = (0..16)
        .map(|k| [(k / 4) * 4, ((k / 2) % 2) * 4, (k % 2) * 4])
        .collect();
    let grid = DualGrid {
        offsets: vec![[0.25, 0.5, 0.75]; cells.len()],
        crossed: vec![[true, false, true]; cells.len()],
        cells: cells.clone(),
    };
    let hierarchy = Hierarchy::new(&cells, &dev)?;
    enc.forward(&grid, &hierarchy, &dev)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)
}

fn run_lato2_stack(swin: bool, i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let spec = StackSpec {
        input: 16,
        channels: 48,
        context: if swin { None } else { Some(32) },
        blocks: 2,
        heads: 2,
        positions: if swin {
            Positions::Absolute
        } else {
            Positions::Rope
        },
        attn: if swin {
            AttnMode::Swin { window: 2 }
        } else {
            AttnMode::Full
        },
    };
    let vb = VarBuilder::from_backend(Box::new(SeededWeights::default()), DType::F32, dev.clone());
    let stack = Stack::load(spec, dtype, vb)?;
    let coords: Vec<[i32; 3]> = (0..24).map(|k| [k / 6, (k / 2) % 3, (k % 2) * 3]).collect();
    let x = seeded_input(&[coords.len(), 16], 0xE106, DType::F32, &dev)?;
    let ctx_coords: Vec<[i32; 3]> = (0..8).map(|k| [k / 4, (k / 2) % 2, k % 2]).collect();
    let ctx = seeded_input(&[ctx_coords.len(), 32], 0xE107, DType::F32, &dev)?;
    let context = (!swin).then_some((&ctx, ctx_coords.as_slice()));
    stack
        .forward(&x, &coords, context)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)
}

fn run_splatting_ssim(i: &Inputs) -> Result<Tensor> {
    let (dev, dtype) = if i.is_reference() {
        (Device::Cpu, DType::F32)
    } else {
        (i.device().clone(), i.dtype())
    };
    let a = seeded_unit_input(&[1, 3, 32, 32], 0xE108, dtype, &dev)?;
    let b = seeded_unit_input(&[1, 3, 32, 32], 0xE109, dtype, &dev)?;
    let w = window(3, &dev)?.to_dtype(dtype)?;
    ssim(&a, &b, &w)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .reshape((1, 1))
}

fn cases() -> Vec<Case> {
    vec![
        Case::new("trellis2_sparse_conv", run_trellis2_sparse_conv),
        Case::new("trellis2_structure_dec", run_trellis2_structure_dec),
        Case::new("trellis2_shape_flow", run_trellis2_shape_flow),
        Case::new("trellis2_shape_dec", run_trellis2_shape_dec),
        Case::new("trellis2_shape_enc", run_trellis2_shape_enc),
        Case::new("lato2_stack_full", |i| run_lato2_stack(false, i)),
        Case::new("lato2_stack_swin", |i| run_lato2_stack(true, i)),
        Case::new("splatting_ssim", run_splatting_ssim),
    ]
}

fn with_baseline(cases: Vec<Case>, baseline: &[Entry]) -> Vec<Case> {
    let cpu = |case: &str, dtype: DType| {
        baseline
            .iter()
            .find(|e| e.case == case && e.dtype == Some(dtype))
            .and_then(|e| e.measured)
    };
    cases
        .into_iter()
        .map(|mut case| {
            for (dtype, floor) in [
                (DType::F32, MIN_F32_TOL),
                (DType::BF16, MIN_BF16_TOL),
                (DType::F16, MIN_F16_TOL),
            ] {
                let from = if dtype == DType::F32 {
                    DType::F16
                } else {
                    dtype
                };
                let tol =
                    cpu(&case.name, from).map_or(floor, |err| (BASELINE_FACTOR * err).max(floor));
                case = case.with_dtype_tolerance(dtype, tol);
            }
            case
        })
        .collect()
}

fn check(device: &Device, backend: &str) {
    let baseline = sweep(&Device::Cpu, &cases());
    let held = with_baseline(cases(), &baseline);
    check_gaps(
        &sweep(device, &held),
        &gap_list(&format!("{backend}-recon")),
    );
}

#[test]
fn cpu_recon_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_recon_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_recon_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}
