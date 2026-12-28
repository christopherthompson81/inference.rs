use super::gguf_experts::{encode_expert_tiles, max_tiles};
use super::gguf_raw::dtype_tag;
use super::utils::set_param;
use super::*;

// One group of 16 values shares a block scale; the rest match NV_* in nvfp4.metal
const GROUP: usize = 16;
const MV_ROWS: usize = 4;
const MV_SIMDGROUPS: usize = 2;
const SIMD_WIDTH: usize = 32;
const MM_XS: usize = 32;
const MM_ROWS: usize = 64;
const MM_THREADS: usize = 128;
// both operands' 32-column step, and after it the products
const MM_THREADGROUP_BYTES: usize = 8192;
// the buffer after those both products share
const IDS_INDEX: usize = 7;
const HAS_SCALES: u32 = 1;
const HAS_BIAS: u32 = 2;
const ROUTED: u32 = 4;

/// Where an NVFP4 weight's codes and block scales are; buffers with byte offsets.
#[derive(Clone, Copy)]
pub enum Nvfp4Layout<'a> {
    /// llama.cpp's blocks, which hold both.
    Gguf((&'a Buffer, usize)),
    /// A checkpoint's two tensors.
    Parts {
        codes: (&'a Buffer, usize),
        scales: (&'a Buffer, usize),
    },
}

/// `experts` matrices of `rows` x `cols`, and what each output takes in f32: `scale`, a factor from `row_scales` (with
/// its stride over experts and over rows) and a bias `[experts, rows]`.
pub struct Nvfp4Weight<'a> {
    pub layout: Nvfp4Layout<'a>,
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub row_scales: Option<((&'a Buffer, usize), [usize; 2])>,
    pub bias: Option<(&'a Buffer, usize)>,
}

/// `count` products a weight row, `per_input` of them sharing each row of `x`; `ids` (u32) names each one's expert.
pub struct Nvfp4Inputs<'a> {
    pub x: (&'a Buffer, usize),
    pub dtype: DType,
    pub count: usize,
    pub per_input: usize,
    pub ids: Option<(&'a Buffer, usize)>,
}

// Nvfp4Dims
fn dims(w: &Nvfp4Weight, xs: &Nvfp4Inputs) -> [u32; 8] {
    let [expert_stride, row_stride] = w.row_scales.map_or([0, 0], |(_, strides)| strides);
    let flags = [
        (w.row_scales.is_some(), HAS_SCALES),
        (w.bias.is_some(), HAS_BIAS),
        (xs.ids.is_some(), ROUTED),
    ]
    .iter()
    .map(|&(set, flag)| if set { flag } else { 0 })
    .sum();
    [
        w.rows as u32,
        w.cols as u32,
        xs.count as u32,
        xs.per_input as u32,
        expert_stride as u32,
        row_stride as u32,
        flags,
        w.scale.to_bits(),
    ]
}

impl Nvfp4Layout<'_> {
    fn tag(&self) -> &'static str {
        match self {
            Self::Gguf(_) => "gguf",
            Self::Parts { .. } => "parts",
        }
    }
}

// the arguments both products share, buffers 0 to 6; an absent one is bound to `x`, which its flag keeps unread
fn bind(encoder: &ComputeCommandEncoderRef, w: &Nvfp4Weight, xs: &Nvfp4Inputs, output: &Buffer) {
    let (codes, scales) = match w.layout {
        Nvfp4Layout::Gguf(blocks) => (blocks, blocks),
        Nvfp4Layout::Parts { codes, scales } => (codes, scales),
    };
    set_params!(
        encoder,
        (
            codes,
            scales,
            xs.x,
            Output::new(output),
            w.row_scales.map_or(xs.x, |(scales, _)| scales),
            w.bias.unwrap_or(xs.x),
            dims(w, xs).as_slice()
        )
    );
}

fn grid(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

/// `(count, rows)` products in `xs.dtype`, each reading its weight anew.
pub fn call_nvfp4_mv(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    w: &Nvfp4Weight,
    xs: &Nvfp4Inputs,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let name = format!("nvfp4_mv_{}_{}", w.layout.tag(), dtype_tag(xs.dtype)?);
    let pipeline = kernels.load_pipeline(device, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    bind(encoder, w, xs, output);
    set_param(encoder, IDS_INDEX, xs.ids.unwrap_or(xs.x));
    encoder.dispatch_thread_groups(
        grid(w.rows.div_ceil(MV_ROWS * MV_SIMDGROUPS), xs.count),
        grid(SIMD_WIDTH * MV_SIMDGROUPS, 1),
    );
    Ok(())
}

/// As [`call_nvfp4_mv`], up to 32 products sharing a decoded weight. Routed ones need `sorted` and `tiles`, scratch of
/// [`gguf_expert_tile_sizes`], and experts that [`supports_gguf_experts_mm`] takes.
pub fn call_nvfp4_mm(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    w: &Nvfp4Weight,
    xs: &Nvfp4Inputs,
    scratch: Option<(&Buffer, &Buffer)>,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    let (routes, tiles, count) = match (xs.ids, scratch) {
        (Some(ids), Some((sorted, tiles))) => {
            encode_expert_tiles(
                device, encoder, kernels, ids, xs.count, w.experts, sorted, tiles,
            )?;
            ((sorted, 0), (tiles, 0), max_tiles(w.experts, xs.count))
        }
        _ => (xs.x, xs.x, xs.count.div_ceil(MM_XS)),
    };
    let name = format!("nvfp4_mm_{}_{}", w.layout.tag(), dtype_tag(xs.dtype)?);
    let pipeline = kernels.load_pipeline(device, name)?;
    encoder.set_compute_pipeline_state(&pipeline);
    bind(encoder, w, xs, output);
    set_param(encoder, IDS_INDEX, routes);
    set_param(encoder, IDS_INDEX + 1, tiles);
    encoder.set_threadgroup_memory_length(0, MM_THREADGROUP_BYTES);
    encoder.dispatch_thread_groups(grid(count, w.rows.div_ceil(MM_ROWS)), grid(MM_THREADS, 1));
    Ok(())
}

/// `xs`' inputs as W4A4 rounds them, `(count, cols)` in f32: E2M1 codes with an E4M3 scale for every 16, under
/// `globals` (f32, one, or one an expert that `xs.ids` names).
pub fn call_nvfp4_round_inputs(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    xs: &Nvfp4Inputs,
    cols: usize,
    globals: (&Buffer, usize),
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let name = format!("nvfp4_round_inputs_{}", dtype_tag(xs.dtype)?);
    let pipeline = kernels.load_pipeline(device, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    let routed = if xs.ids.is_some() { ROUTED } else { 0 };
    let (count, per_input) = (xs.count as u32, xs.per_input as u32);
    let dims = [0, cols as u32, count, per_input, 0, 0, routed, 0];
    set_params!(
        encoder,
        (
            xs.x,
            Output::new(output),
            globals,
            dims.as_slice(),
            xs.ids.unwrap_or(xs.x)
        )
    );
    let groups = cols / GROUP;
    let width = groups.min(pipeline.max_total_threads_per_threadgroup());
    encoder.dispatch_threads(grid(groups, xs.count), grid(width, 1));
    Ok(())
}
