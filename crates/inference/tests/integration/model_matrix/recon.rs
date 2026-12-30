//! The op matrix (`inference_tensor::op_matrix`) over tiny 3D reconstruction / generation modules (TRELLIS.2
//! SparseConv, StructureDecoder, ShapeFlow DiT, ShapeDecoder, ShapeEncoder, LATO.2 full and shifted-window sparse
//! transformers, and Gaussian splatting SSIM and gsplat) on CPU, CUDA, and Vulkan in F32, BF16, and F16.

use inference_nn::gsplat::{self, CHANNELS, Camera, Frame, Gaussians, RasterSettings};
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
use inference_tensor::op_matrix::{Case, Entry, Inputs};
use inference_tensor::{DType, Device, Result, Tensor};

use super::{
    BASELINE_FACTOR, SeededWeights, check_matrix, exact_cpu, seeded_input, seeded_unit_input,
};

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
    i.forward(|| conv.forward(&feats, &neighbors))?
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
    let out = i
        .forward(|| dec.forward(&latent))?
        .to_device(&Device::Cpu)?;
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
    i.forward(|| flow.forward(&x, 500.0, &rope, &kv))?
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
    let (sparse, _) = i.forward(|| dec.forward(&coords, &latents, Some(&guide), &mut |_, _| {}))?;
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
    i.forward(|| enc.forward(&grid, &hierarchy, &dev))?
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
    i.forward(|| stack.forward(&x, &coords, context))?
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
    i.forward(|| ssim(&a, &b, &w))?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .reshape((1, 1))
}

#[allow(clippy::cast_precision_loss)]
fn run_splatting_gsplat(i: &Inputs) -> Result<Tensor> {
    const N: usize = 24;
    const W: usize = 64;
    const H: usize = 48;
    let dev = if i.is_reference() {
        Device::Cpu
    } else {
        i.device().clone()
    };
    let mut state = 0xE10A_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let means_v: Vec<f32> = (0..N)
        .flat_map(|_| [next() * 2.0 - 1.0, next() * 1.4 - 0.7, 3.0 + next() * 2.0])
        .collect();
    let quats_v: Vec<f32> = (0..N * 4).map(|_| next() * 2.0 - 1.0).collect();
    let scales_v: Vec<f32> = (0..N * 3).map(|_| -2.2 + next() * 0.8).collect();
    let logits_v: Vec<f32> = (0..N).map(|_| next() * 2.0 - 0.5).collect();
    let sh0_v: Vec<f32> = (0..N * 3).map(|_| next() * 2.0 - 1.0).collect();
    let gate_v: Vec<f32> = (0..N).map(|_| 0.3 + next() * 0.7).collect();
    let v_img_v: Vec<f32> = (0..H * W * CHANNELS).map(|_| next()).collect();
    let v_alp_v: Vec<f32> = (0..H * W).map(|_| next()).collect();

    let means = Tensor::from_vec(means_v, (N, 3), &dev)?;
    let quats = Tensor::from_vec(quats_v, (N, 4), &dev)?;
    let log_scales = Tensor::from_vec(scales_v, (N, 3), &dev)?;
    let logit_opacities = Tensor::from_vec(logits_v, (N,), &dev)?;
    let sh0 = Tensor::from_vec(sh0_v, (N, 3), &dev)?;
    let gate = Tensor::from_vec(gate_v, (N,), &dev)?;
    let v_image = Tensor::from_vec(v_img_v, (H, W, CHANNELS), &dev)?;
    let v_alpha = Tensor::from_vec(v_alp_v, (H, W), &dev)?;

    let camera = Camera {
        viewmat: [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ],
        k: [60., 0., W as f32 / 2.0, 0., 60., H as f32 / 2.0, 0., 0., 1.],
        width: W,
        height: H,
    };
    let frame = Frame {
        gaussians: Gaussians {
            means: &means,
            quats: &quats,
            log_scales: &log_scales,
            logit_opacities: &logit_opacities,
            sh0: &sh0,
        },
        gate: Some(&gate),
        camera,
        settings: RasterSettings::default(),
    };
    let r = i.forward(|| gsplat::render(&frame))?;
    let g = i.forward(|| gsplat::render_backward(&frame, &r, &v_image, &v_alpha, true))?;
    let grad2d = Tensor::zeros((N,), DType::F32, &dev)?;
    let count = Tensor::zeros((N,), DType::F32, &dev)?;
    let max_radii = Tensor::zeros((N,), DType::F32, &dev)?;
    i.forward(|| gsplat::densify_stats(&r, &g.means2d, &camera, &grad2d, &count, &max_radii))?;

    let parts = [
        r.image.flatten_all()?,
        r.alpha.flatten_all()?,
        g.means.flatten_all()?,
        g.quats.flatten_all()?,
        g.log_scales.flatten_all()?,
        g.logit_opacities.flatten_all()?,
        g.sh0.flatten_all()?,
        g.gate.expect("gated").flatten_all()?,
        g.means2d_abs.expect("abs_grad").flatten_all()?,
        grad2d,
        count,
        max_radii,
    ];
    let refs: Vec<&Tensor> = parts.iter().collect();
    let flat = Tensor::cat(&refs, 0)?.to_device(&Device::Cpu)?;
    let len = flat.elem_count();
    flat.reshape((1, len))
}

fn cases() -> Vec<Case> {
    let mut gsplat_case = Case::new("splatting_gsplat", run_splatting_gsplat);
    gsplat_case.dtypes = &[DType::F32];
    vec![
        Case::new("trellis2_sparse_conv", run_trellis2_sparse_conv).fixed_reference(),
        Case::new("trellis2_structure_dec", run_trellis2_structure_dec).fixed_reference(),
        Case::new("trellis2_shape_flow", run_trellis2_shape_flow).fixed_reference(),
        Case::new("trellis2_shape_dec", run_trellis2_shape_dec).fixed_reference(),
        Case::new("trellis2_shape_enc", run_trellis2_shape_enc).fixed_reference(),
        Case::new("lato2_stack_full", |i| run_lato2_stack(false, i)).fixed_reference(),
        Case::new("lato2_stack_swin", |i| run_lato2_stack(true, i)).fixed_reference(),
        Case::new("splatting_ssim", run_splatting_ssim).fixed_reference(),
        gsplat_case.fixed_reference(),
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
    check_matrix(
        device,
        cases(),
        with_baseline,
        "recon",
        &format!("{backend}-recon"),
    );
}

#[test]
fn cpu_recon_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[test]
fn exact_cpu_recon_matrix_matches_its_gap_list() {
    exact_cpu();
    check(&Device::Cpu, "cpu-exact");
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

#[cfg(feature = "metal")]
#[test]
fn metal_recon_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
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
