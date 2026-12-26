//! Expert stacks read from a GGUF file, on every backend that runs them, against dense experts of the same values.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::io::Write as _;
use std::{collections::HashMap, sync::Arc};

use inference_quant::{
    GgufArchive, GgufBindingMap, GgufTensorBinding, GgufType, GgufWeightSource, ShardedSafeTensors,
};
use inference_tensor::{DType, Device, IndexOp, Result, Tensor, nn::ops::silu};

use super::{ExpertProjNames, MoEExperts, MoEExpertsConfig};
use crate::layers::Activation;

const EXPERTS: usize = 6;
const TOPK: usize = 2;
const HIDDEN: usize = 512;
const INTER: usize = 256;
const SLOTS: usize = 3;
// a decode step, a verify step, and a prompt the grouped kernels take
const TOKENS: [usize; 3] = [1, 5, 80];
// int8 activations, and BF16 outputs
const MAX_ERROR: f32 = 0.02;
const ALIGNMENT: usize = 32;
const NVFP4_KS: u32 = 168;
// the UE4M3 scale 256, near the largest, as ik_llama.cpp's encoder fits a row; sums of such blocks overflow f16
const ROW_BLOCK_SCALE: u8 = 0x78;
const ROW_SCALE: f32 = 1.0 / 8192.0;

struct Stored {
    name: String,
    ty: u32,
    dims: Vec<usize>,
    bytes: Vec<u8>,
}

fn gguf_bytes(tensors: &[Stored]) -> Vec<u8> {
    fn len(out: &mut Vec<u8>, n: usize) {
        out.extend((n as u64).to_le_bytes());
    }
    fn string(out: &mut Vec<u8>, s: &str) {
        len(out, s.len());
        out.extend(s.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    len(&mut out, tensors.len());
    len(&mut out, 0);
    let mut offset = 0;
    for t in tensors {
        string(&mut out, &t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().rev().for_each(|&d| len(&mut out, d));
        out.extend(t.ty.to_le_bytes());
        len(&mut out, offset);
        offset += t.bytes.len().next_multiple_of(ALIGNMENT);
    }
    for t in tensors {
        out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
        out.extend(&t.bytes);
    }
    out
}

/// `[gate, up, down]`'s names and shapes.
const STACKS: [(&str, usize, usize); 3] = [
    ("blk.0.ffn_gate_exps.weight", INTER, HIDDEN),
    ("blk.0.ffn_up_exps.weight", INTER, HIDDEN),
    ("blk.0.ffn_down_exps.weight", HIDDEN, INTER),
];

struct Fixture {
    _file: tempfile::NamedTempFile,
    source: Arc<GgufWeightSource>,
    // the values the file's stacks stand for, on the host
    dense: Vec<Tensor>,
}

fn open(tensors: &[Stored], bindings: GgufBindingMap) -> Result<Fixture> {
    let mut file = tempfile::NamedTempFile::new()?;
    file.write_all(&gguf_bytes(tensors))?;
    file.flush()?;
    let archive = Arc::new(GgufArchive::open_file(file.path())?);
    let source = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
    let dense = ["gate_proj", "up_proj", "down_proj"]
        .iter()
        .map(|p| {
            source
                .materialize_tensor(&format!("experts.{p}.weight"), &Device::Cpu)?
                .to_dtype(DType::F32)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Fixture {
        _file: file,
        source,
        dense,
    })
}

fn separate_bindings() -> GgufBindingMap {
    ["gate_proj", "up_proj", "down_proj"]
        .iter()
        .zip(STACKS)
        .fold(GgufBindingMap::new(), |map, (p, (name, ..))| {
            map.with_binding(
                format!("experts.{p}.weight"),
                GgufTensorBinding::tensor(name),
            )
        })
}

fn load(fixture: &Fixture, device: &Device, slots: Option<usize>) -> Result<MoEExperts> {
    let vb = ShardedSafeTensors::wrap(HashMap::new(), DType::F32, device.clone())
        .with_weight_source(fixture.source.clone())
        .with_moe_expert_cache(slots);
    let comm = Arc::new(inference_quant::Comm::from_device(
        inference_quant::Id::new(),
        &Device::Cpu,
        0,
        1,
    )?);
    let cfg = MoEExpertsConfig {
        num_experts: EXPERTS,
        num_experts_per_tok: TOPK,
        hidden_size: HIDDEN,
        moe_intermediate_size: INTER,
        expert_proj_names: ExpertProjNames::DEFAULT,
        gated: true,
    };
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

fn dense_output(dense: &[Tensor], xs: &Tensor, ids: &[u32], weights: &[f32]) -> Result<Tensor> {
    let rows = (0..xs.dim(0)?)
        .map(|t| {
            let x = xs.narrow(0, t, 1)?;
            let mut out = Tensor::zeros((1, HIDDEN), DType::F32, &Device::Cpu)?;
            for k in 0..TOPK {
                let e = ids[t * TOPK + k] as usize;
                let project = |p: usize, x: &Tensor| x.matmul(&dense[p].i(e)?.t()?.contiguous()?);
                let hidden = (silu(&project(0, &x)?)? * project(1, &x)?)?;
                let y = project(2, &hidden)?;
                out = (out + y.affine(f64::from(weights[t * TOPK + k]), 0.)?)?;
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&rows, 0)
}

fn check(fixture: &Fixture, device: &Device, slots: Option<usize>) -> Result<()> {
    let experts = load(fixture, device, slots)?;
    assert_eq!(experts.is_offloaded(), slots.is_some() && !device.is_cpu());
    for tokens in TOKENS.into_iter().chain([1; 4]) {
        let xs = Tensor::randn(0f32, 1f32, (tokens, HIDDEN), &Device::Cpu)?;
        let ids = (0..tokens)
            .flat_map(|t| [t % EXPERTS, (t * 5 + 3) % EXPERTS])
            .map(|e| e as u32)
            .collect::<Vec<_>>();
        let weights = (0..tokens).flat_map(|_| [0.7f32, 0.3]).collect::<Vec<_>>();
        let expected = dense_output(&fixture.dense, &xs, &ids, &weights)?;
        let actual = experts
            .forward(
                &xs.unsqueeze(0)?.to_device(device)?,
                Tensor::from_vec(weights, (tokens, TOPK), device)?,
                &Tensor::from_vec(ids, (tokens, TOPK), device)?,
            )?
            .squeeze(0)?
            .to_device(&Device::Cpu)?;
        let norm = |t: &Tensor| t.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>();
        let error = norm(&(actual - &expected)?)? / norm(&expected)?;
        assert!(
            error < MAX_ERROR,
            "{device:?}, {slots:?} cached, {tokens} tokens: off by {error}"
        );
        device.synchronize()?;
    }
    Ok(())
}

fn check_on(fixture: &Fixture, device: Result<Device>) -> Result<()> {
    let Ok(device) = device else {
        return Ok(());
    };
    check(fixture, &device, None)?;
    check(fixture, &device, Some(SLOTS))
}

// one stack's rows, each a scale and its NVFP4 blocks
fn nvfp4_ks_stack(name: &str, rows: usize, cols: usize, seed: u32) -> Stored {
    let ty = GgufType::Nvfp4;
    let row_bytes = inference_quant::GgufDType::new(NVFP4_KS)
        .row_size(cols)
        .expect("whole blocks");
    let mut meta = vec![0; row_bytes - ty.row_bytes(cols).expect("whole blocks")];
    let mut state = seed.wrapping_mul(2_654_435_761) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut bytes = Vec::new();
    for row in 0..EXPERTS * rows {
        // neighbouring rows and experts apart, so a scale taken from another shows
        let scale = ROW_SCALE * (1.0 + (row * 7 % 11) as f32 * 0.5);
        meta[..4].copy_from_slice(&scale.to_le_bytes());
        bytes.extend(&meta);
        for _ in 0..cols / ty.block_size() {
            bytes.extend([ROW_BLOCK_SCALE; 4]);
            bytes.extend((4..ty.type_size()).map(|_| (next() >> 8) as u8));
        }
    }
    Stored {
        name: name.to_string(),
        ty: NVFP4_KS,
        dims: vec![EXPERTS, rows, cols],
        bytes,
    }
}

fn nvfp4_ks_fixture() -> Result<Fixture> {
    let stacks = STACKS
        .iter()
        .zip(1..)
        .map(|(&(name, rows, cols), seed)| nvfp4_ks_stack(name, rows, cols, seed))
        .collect::<Vec<_>>();
    open(&stacks, separate_bindings())
}

#[test]
fn row_scaled_stacks_match_dense_experts() -> Result<()> {
    check(&nvfp4_ks_fixture()?, &Device::Cpu, None)
}

#[cfg(feature = "cuda")]
#[test]
fn row_scaled_stacks_match_dense_experts_on_cuda() -> Result<()> {
    check_on(&nvfp4_ks_fixture()?, Device::new_cuda(0))
}

#[test]
fn row_scaled_stacks_match_dense_experts_on_vulkan() -> Result<()> {
    check_on(&nvfp4_ks_fixture()?, Device::new_vulkan(0))
}

// a stack of each expert's gate rows then its up rows, read as two
#[test]
fn a_fused_row_scaled_stack_matches_dense_experts() -> Result<()> {
    const GATE_UP: &str = "blk.0.ffn_gate_up_exps.weight";
    let (down, rows, cols) = STACKS[2];
    let stacks = [
        nvfp4_ks_stack(GATE_UP, 2 * INTER, HIDDEN, 1),
        nvfp4_ks_stack(down, rows, cols, 2),
    ];
    let half =
        |start| GgufTensorBinding::slice(GgufTensorBinding::tensor(GATE_UP), 1, start, INTER);
    let bindings = GgufBindingMap::new()
        .with_binding("experts.gate_proj.weight", half(0))
        .with_binding("experts.up_proj.weight", half(INTER))
        .with_binding("experts.down_proj.weight", GgufTensorBinding::tensor(down));
    let fixture = open(&stacks, bindings)?;
    check(&fixture, &Device::Cpu, None)?;
    #[cfg(feature = "cuda")]
    check_on(&fixture, Device::new_cuda(0))?;
    Ok(())
}
